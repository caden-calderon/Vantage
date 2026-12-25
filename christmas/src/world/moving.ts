import { Group, Mesh, NodeMaterial, Object3D, type Vector3 } from 'three/webgpu';
import { Fn as flow, attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, modelWorldMatrix, texture, varyingProperty } from 'three/tsl';
import { shader } from '../core/shader';
import type { Model, World } from './data';
import { DISTANCE } from './haze';
import { D, W, way } from './layout';
import { type Light, airAt } from './light';
import type { Power } from './power';
import { shapeOf, stuffOf } from './solids';
import type { View } from './view';

const Fn = flow as unknown as (f: () => unknown) => () => never;
const f = (n: number) => n.toFixed(6);
/** The toy track round the great tree, as tools/props/park.py lays it: half its straights, the radius of its bends. */
const STRAIGHT = 0.5, BEND = 1.2, ROUND = 2 * Math.PI * BEND + 4 * STRAIGHT;
/** Metres a second, and from one car to the next. */
const SPEED = 0.34, GAP = 0.31, CARS = 4;
/** Height of the swings' bar, and seconds a swing takes there and back. */
const BAR = 2.32, SWING = 2.75;
/** Thirty-three and a third a minute, in radians a second. */
const TURNS = (100 / 3 / 60) * 2 * Math.PI;
/** Metres from which nobody sees what lies on a plate, and how near behind one's back it may still change. */
const UNSEEN = 40, BEHIND = 2.5;

/** The few things that move by themselves: a toy train going round for nobody, one swing of two that has not come to rest, a record that has run out; and what somebody has eaten, or left, when one looks again. */
export class Moving {
  readonly group = new Group();
  private owned: { dispose(): void }[] = [];
  private train: Mesh[] = [];
  private seats: Object3D[] = [];
  private went = 0;
  private speed = SPEED;
  private records: { mesh: Mesh; x: number; y: number; z: number; circuit: number; pace: number; turned: number }[] = [];
  private laid: { mesh: Mesh; x: number; z: number; circuit: number; after: boolean }[] = [];
  /** Which circuits' things are already as he left them, and whether he has been. */
  private changed = new Set<number>();
  private been = false;
  /** In the first frame everything is drawn, near or not: no shader is left to be built on the way. The second already holds what rooms mirror. */
  private first = 1;
  private tree;
  private frame;

  constructor(private view: View, private world: World, private light: Light, private power: Power) {
    const thing = (name: string) => world.head.things.find((t) => t.asset === name);
    this.tree = thing('train'); this.frame = thing('swings');
    const { moving } = world, engine = moving.get('train_engine'), car = moving.get('train_car'), bare = moving.get('swing_seat'), snowy = moving.get('swing_seat_snow'), park = world.head.lots.length + 1;
    if (this.tree && engine && car) for (let i = 0; i <= CARS; i++) this.train.push(this.make(i ? car : engine, park, i && i % 2 ? [0.62, 0.16, 0.12] : i ? [0.16, 0.34, 0.2] : null));
    if (this.frame && bare && snowy) for (const [m, x] of [[bare, -0.72], [snowy, 0.72]] as const) {
      const hook = new Object3D(), mesh = this.make(m, park, null);
      hook.position.set(x, BAR, 0); hook.add(mesh);
      this.seats.push(hook);
      this.group.add(hook);
    }
    const disc = moving.get('record_lp');
    if (disc) for (const [x, y, z, circuit, light] of world.head.spins ?? []) { const mesh = this.make(disc, circuit, null, light); this.records.push({ mesh, x, y, z, circuit, pace: TURNS, turned: 0 }); this.group.add(mesh); }
    for (const { asset, at: [x, y, z], yaw, after, circuit, light } of world.head.eve ?? []) {
      const m = moving.get(asset);
      if (!m) continue;
      const mesh = this.make(m, circuit, null, light);
      mesh.position.y = y; mesh.rotation.y = yaw;
      this.laid.push({ mesh, x, z, circuit, after: !!after });
      this.group.add(mesh);
    }
    this.group.add(...this.train);
  }

  /** He has been: from now on things change where nobody looks. */
  visited(): void { this.been = true; }

  /** `paint` recolours what is neutral on it. `given`: the light that falls on it from above in a room, lamps as r, g, b, then sky. */
  private make(m: Model, circuit: number, paint: number[] | null, given?: number[] | null): Mesh {
    const part = m.parts.near, g = shapeOf(m, 'near'), n = new NodeMaterial(), v = this.view, { code, inputs } = stuffOf(this.world);
    const p = varyingProperty('vec4', 'vMoveP'), nrm = varyingProperty('vec3', 'vMoveN'), uv = varyingProperty('vec2', 'vMoveUv'), tint = varyingProperty('vec4', 'vMoveTint'), lit = varyingProperty('vec3', 'vMoveLit');
    const put = shader<'mat4'>(`
fn putMoving(place: vec4u, normal: vec4f, coords: vec4f, world: mat4x4f, sodium: vec3f, air3: texture_3d<f32>, mains: texture_2d<f32>, smooth_: sampler) -> mat4x4f {
  let q = vec3f(place.xyz) / 65535.0 * vec3f(${part.lo.map((x, i) => f(part.hi[i] - x)).join(', ')}) + vec3f(${part.lo.map(f).join(', ')});
  let w = (world * vec4f(q, 1.0)).xyz; let n = normalize((world * vec4f(normal.xyz, 0.0)).xyz);
  return mat4x4f(vec4f(w, f32(place.w)), vec4f(n, 0.0), vec4f(airAt(w + n * 0.5, sodium, air3, mains, smooth_), 0.0), vec4f(vec2f(${f(part.tile[0])}, ${f(part.tile[1])}) + coords.xy * vec2f(${f(part.tile[2] - part.tile[0])}, ${f(part.tile[3] - part.tile[1])}), 0.0, 0.0));
}`, [airAt]);
    n.vertexNode = Fn(() => {
      const a = put({ place: attribute('place', 'uvec4'), normal: attribute('normal', 'vec4'), coords: attribute('coords', 'vec4'), world: modelWorldMatrix, ...this.light.place }).toVar() as unknown as { element(i: number): { xyz: never; xy: never } };
      p.assign(a.element(0) as never); nrm.assign(a.element(1).xyz); lit.assign(a.element(2).xyz); uv.assign(a.element(3).xy); tint.assign(attribute('tint', 'vec4'));
      return cameraProjectionMatrix.mul(cameraViewMatrix).mul(a.element(0).xyz);
    })();
    n.fragmentNode = shader(`
fn drawMoving(p: vec4f, n0: vec3f, uv: vec2f, tint: vec4f, lit: vec3f, eye: vec3f, night: vec3f, own: texture_2d<f32>, colour: texture_2d_array<f32>, relief: texture_2d_array<f32>, smp: sampler) -> vec4f {
  let away = distance(p.xyz, eye); let up = textureLoad(own, vec2i(${circuit}, 0), 0);
  var t = tint;
  ${paint ? `let grey = max(t.r, max(t.g, t.b)) - min(t.r, min(t.g, t.b)); t = mix(vec4f(vec3f(${paint.map(f).join(', ')}) * (t.r + t.g + t.b), t.a), t, smoothstep(0.02, 0.06, grey));` : ''}
  let s = stuffAt(p.w, uv, dpdx(uv), dpdy(uv), normalize(n0), dpdx(p.xyz), dpdy(p.xyz), t, colour, relief, smp);
  var sum = s.albedo * 0.3183 * ${given ? `(vec3f(${given.slice(0, 3).map(f).join(', ')}) * up.rgb + night * ${f(given[3])}) * (0.68 + 0.32 * s.n.y)` : '(lit * 0.4 * (0.75 + 0.25 * s.n.y) + night * (0.55 + 0.45 * s.n.y))'};
  if (s.kind > 1.5 && s.kind < 2.5) { sum = tint.rgb * tint.a * 0.16 * up.rgb; }
  return vec4f(sum, exp(-${DISTANCE} * away));
}`, [code as never])({ p, n0: nrm, uv, tint, lit, eye: cameraPosition, night: v.night, own: texture(this.power.circuits), ...inputs }) as never;
    const mesh = new Mesh(g, n);
    mesh.frustumCulled = false;
    this.owned.push(g, n);
    return mesh;
  }

  /** Where the track is `s` metres along it, and which way it runs: across, away, angle. As `oval` in tools/props/park.py. */
  private track(s: number): [number, number, number] {
    const arc = Math.PI * BEND;
    s = ((s % ROUND) + ROUND) % ROUND;
    if (s < 2 * STRAIGHT) return [s - STRAIGHT, -BEND, 0];
    let u = (s - 2 * STRAIGHT) / BEND;
    if (u < Math.PI) return [STRAIGHT + BEND * Math.sin(u), -BEND * Math.cos(u), u];
    const v = s - 2 * STRAIGHT - arc;
    if (v < 2 * STRAIGHT) return [STRAIGHT - v, BEND, Math.PI];
    u = (v - 2 * STRAIGHT) / BEND;
    return [-STRAIGHT - BEND * Math.sin(u), BEND * Math.cos(u), Math.PI + u];
  }

  follow(now: number, eye: Vector3, dt: number): void {
    const near = (t: { x: number; z: number }) => Math.hypot(way(eye.x, t.x, W), way(eye.z, t.z, D));
    if (this.tree) {
      const t = this.tree, seen = near(t) < 45, up = this.power.up[this.world.head.lots.length + 1];
      // Runs down when the power goes, and takes a while to get going again.
      this.speed += (SPEED * (up > 0.7 ? up : 0) - this.speed) * (1 - Math.exp(-dt * 1.6));
      this.went = dt ? this.went + this.speed * dt : now * SPEED;
      const c = Math.cos(t.yaw), s = Math.sin(t.yaw), x0 = eye.x + way(eye.x, t.x, W), z0 = eye.z + way(eye.z, t.z, D);
      this.train.forEach((m, i) => {
        m.visible = seen;
        const [x, y, a] = this.track(this.went - i * GAP - (i ? 0.04 : 0));
        // Blender's y runs away from the page's z; the nose points along -y there, +z here.
        m.position.set(x0 + x * c - y * s, t.y, z0 - x * s - y * c);
        m.rotation.y = t.yaw + a + Math.PI / 2;
      });
    }
    for (const r of this.records) {
      r.mesh.visible = near(r) < 14 || this.first > 0;
      // A heavy platter: without power it goes round a few times more.
      const up = this.power.up[r.circuit];
      r.pace += (TURNS * (up > 0.7 ? up : 0) - r.pace) * (1 - Math.exp(-dt / (up > 0.7 ? 0.8 : 3.2)));
      r.turned = dt ? r.turned + r.pace * dt : now * TURNS;
      r.mesh.position.set(eye.x + way(eye.x, r.x, W), r.y, eye.z + way(eye.z, r.z, D));
      r.mesh.rotation.y = -r.turned % (2 * Math.PI);
    }
    if (this.been) for (const c of new Set(this.laid.map((q) => q.circuit))) if (!this.changed.has(c) && this.laid.every((q) => q.circuit !== c || this.unseen(eye, q))) this.changed.add(c);
    for (const q of this.laid) {
      const dx = way(eye.x, q.x, W), dz = way(eye.z, q.z, D), far = Math.hypot(dx, dz);
      q.mesh.position.x = eye.x + dx; q.mesh.position.z = eye.z + dz;
      q.mesh.visible = (this.changed.has(q.circuit) === q.after && far < UNSEEN) || this.first > 0;
    }
    this.first--;
    if (this.frame) {
      const t = this.frame, c = Math.cos(t.yaw), s = Math.sin(t.yaw), x0 = eye.x + way(eye.x, t.x, W), z0 = eye.z + way(eye.z, t.z, D);
      this.seats.forEach((h, i) => {
        h.visible = near(t) < 60;
        const x = i ? 0.72 : -0.72;
        h.position.set(x0 + x * c, t.y + BAR + 0.035, z0 - x * s);
        h.rotation.set(0, t.yaw, 0);
        // Slower and slower but never still: somebody has only just got off.
        h.children[0].rotation.x = i ? 0.006 * Math.sin(now * 0.9) : 0.17 * Math.sin((now * 2 * Math.PI) / SWING) * (0.8 + 0.2 * Math.sin(now * 0.13));
      });
    }
  }

  private unseen(eye: Vector3, q: { x: number; z: number }): boolean {
    const dx = way(eye.x, q.x, W), dz = way(eye.z, q.z, D), far = Math.hypot(dx, dz), a = this.view.ahead.value;
    return far > UNSEEN || (far > BEHIND && (dx * a.x + dz * a.z) / (far * Math.max(0.05, Math.hypot(a.x, a.z))) < 0);
  }

  dispose(): void { for (const d of this.owned) d.dispose(); }
}
