import { DoubleSide, Mesh, NodeMaterial, Vector3 } from 'three/webgpu';
import { positionWorld, smoothstep, uniform, vec4 } from 'three/tsl';
import type { Step } from '../../core/walker';
import { shader } from '../../core/shader';
import type { Carvings } from './carvings';
import { HALF_WIDTH, LAKE_Y } from './layout';
import { MOODS } from './moods';

/** Things that are not as they should be. All are off until asked for: the number keys, or ?strange=hush,company */
export const ODDITIES = ['hush', 'company', 'colossus', 'wake', 'above', 'bell', 'lions'] as const;
export type Oddity = (typeof ODDITIES)[number];

/** Whose steps fall behind yours: how far back they keep, how close they let you come before they stand, and the length of one. */
const BEHIND = 2.2, PACE = 0.72, OFFSIDE = 0.62;

/**
 * Someone walks behind you, barefoot, in step with nobody. Only their prints are ever there, and never a new one while you look:
 * turn round and they have stopped, both feet together. When you stop, they take one step more.
 */
class Company {
  private path: Vector3[] = [];
  private gone = 0;
  private left = false;
  private standing = false;
  private late = 0;

  clear(): void { this.path = []; this.gone = 0; this.standing = false; }

  /** Gives a step to press into the snow when one is taken. */
  update(dt: number, at: Vector3, ahead: Vector3, speed: number): Step | null {
    const { path } = this, last = path[path.length - 1];
    if (last && last.distanceTo(at) > 30) this.clear();
    if (!last || last.distanceTo(at) > 0.12) path.push(at.clone());
    if (path.length > 400) { path.shift(); this.gone = Math.max(0, this.gone - 1); }
    // How far along your own way they are, and how far that is behind.
    let left = 0;
    for (let i = this.gone + 1; i < path.length; i++) left += path[i].distanceTo(path[i - 1]);
    const going = speed > 0.3, due = left > BEHIND + (this.standing ? 1.2 : 0);
    if (!going) this.late += dt; else this.late = 0;
    const settle = !going && !this.standing && this.late > 0.55;
    if (!due && !settle) return null;
    let i = this.gone, way = 0;
    while (i < path.length - 1 && way < PACE) { i++; way += path[i].distanceTo(path[i - 1]); }
    if (i === this.gone || (settle && left < 1.5)) return null;
    const p = path[i], q = path[this.gone], dx = p.x - q.x, dz = p.z - q.z, long = Math.hypot(dx, dz);
    if (long < 0.05) { this.gone = i; return null; }
    // Never where it could be seen to happen.
    const to = new Vector3().subVectors(p, at).setY(0), far = to.length();
    if (far < 1.1 || to.dot(ahead) / Math.max(far, 0.01) > -0.15) return null;
    this.gone = i;
    this.left = !this.left;
    this.standing = settle;
    const heading = Math.atan2(-dx, -dz), side = OFFSIDE + (this.left ? -0.1 : 0.1);
    let x = p.x + Math.cos(heading) * side, z = p.z - Math.sin(heading) * side;
    if (Math.abs(x) > HALF_WIDTH - 0.5) { x = p.x - Math.cos(heading) * (OFFSIDE + (this.left ? 0.1 : -0.1)); z = p.z + Math.sin(heading) * (OFFSIDE + (this.left ? 0.1 : -0.1)); }
    return { x, z, heading, left: this.left, bare: true };
  }

  /** The world was moved under the walker. */
  shift(z: number): void { for (const p of this.path) p.z += z; }
}

/** Where the mirror overhead comes to rest, and where nothing of it can be seen yet. */
const LOW = 9.5, HIGH = 60;

/** How much of a lamp's light there is at a place. wake: where the light is, how far it reaches, how much of the rest is gone. */
export const awake = shader<'float'>(`
fn awake(z: f32, wake: vec3f) -> f32 {
  return 1.0 - wake.z * smoothstep(wake.y * 0.45, wake.y, abs(z - wake.x));
}`);

export class Strange {
  readonly on: Record<Oddity, boolean> = { hush: false, company: false, colossus: false, wake: false, above: false, bell: false, lions: false };
  /** How fast the snow's time runs. */
  readonly flow = uniform(1);
  /** Seconds the snow's clock is behind. */
  behind = 0;
  readonly wake = uniform(new Vector3(0, 19, 0));
  /** Another bridge hangs overhead, this one upside down, as if in a mirror at this height; 0 when there is none. It comes down out of the dark, and goes back up. */
  readonly above = uniform(0);
  /** Something out on the ice, a hundred metres tall. It has no light of its own and the haze hides it: only a lit cloud behind it shows its shape. */
  readonly colossus: Mesh;
  onStep: (s: Step) => void = () => {};
  /** A new hill begins: which mood it has. */
  onHill: (mood: number) => void = () => {};
  private hill = NaN;
  private company = new Company();
  private still = 0;
  private shown = false;
  private tall: number;
  /** A lion side on is easier to tell than one face to face. */
  private askew = 0.9;

  constructor(carvings: Carvings) {
    const lion = carvings.lions[1] ?? carvings.lions[0], shape = lion.shapes.near ?? lion.shapes.mid!;
    shape.computeBoundingBox();
    this.tall = shape.boundingBox!.max.y - shape.boundingBox!.min.y;
    const m = new NodeMaterial();
    // Alpha is how much light the air lets through from there: little enough to be lost, just more than open sky where
    // it blots out the cloud. Toward the ice there is more snow in the way, and less of it to see.
    m.fragmentNode = vec4(0, 0, 0, smoothstep(LAKE_Y, LAKE_Y + 60, positionWorld.y).mul(0.0075).add(0.0365));
    m.side = DoubleSide;
    this.colossus = new Mesh(shape, m);
    this.colossus.frustumCulled = false;
    this.colossus.scale.setScalar(0);
  }

  /** `awake`, for the page. */
  wakes(z: number): number {
    const w = this.wake.value, t = Math.max(0, Math.min(1, (Math.abs(z - w.x) - w.y * 0.45) / (w.y * 0.55)));
    return 1 - w.z * t * t * (3 - 2 * t);
  }

  set(names: string): void { for (const n of names.split(',')) if (n in this.on) this.on[n as Oddity] = true; }
  toggle(i: number): void { const n = ODDITIES[i]; if (n) this.on[n] = !this.on[n]; }

  /** Lightning is about to come from there: whatever stands in front of it will be seen. */
  rise(eye: Vector3, toward: Vector3): void {
    if (!this.on.colossus) return;
    const c = this.colossus, away = 175, k = 92 / this.tall, flat = Math.hypot(toward.x, toward.z), x = toward.x / flat, z = toward.z / flat;
    c.scale.setScalar(k);
    // Lions look along -x of their own; this one looks here.
    c.rotation.y = Math.atan2(-z, x) + this.askew;
    c.position.set(eye.x + x * away, LAKE_Y - c.geometry.boundingBox!.min.y * k, eye.z + z * away);
  }

  update(dt: number, eye: Vector3, ahead: Vector3, speed: number, lit: boolean, mood: number): void {
    // Half way through the melt; and not again for wavering about on the border.
    if (Number.isNaN(this.hill)) this.hill = Math.round(mood);
    const off = mood - this.hill, n = MOODS.length;
    if (Math.abs(off - n * Math.round(off / n)) > 0.6) { this.hill = Math.round(mood); if (this.on.bell) this.onHill(this.hill); }
    this.still = speed > 0.12 ? 0 : this.still + dt;
    const goal = this.on.hush && this.still > 0.6 ? 0 : 1, f = this.flow;
    f.value += (goal - f.value) * (1 - Math.exp(-dt / (goal ? 0.45 : 1.5)));
    if (Math.abs(goal - f.value) < 0.004) f.value = goal;
    this.behind += dt * (1 - f.value);

    const w = this.wake.value;
    w.z += ((this.on.wake ? 0.985 : 0) - w.z) * (1 - Math.exp(-dt * 0.8));
    if (w.z < 0.001) { w.z = 0; w.x = eye.z; } else w.x += (eye.z - w.x) * (1 - Math.exp(-dt * 0.9));

    const h = this.above;
    if (this.on.above) h.value = h.value ? h.value + (LOW - h.value) * (1 - Math.exp(-dt * 0.13)) : this.shown ? HIGH : LOW;
    else if (h.value && (h.value += dt * (1.5 + (h.value - LOW) * 0.5)) > HIGH) h.value = 0;
    if (this.on.company) { const s = this.company.update(dt, eye, ahead, speed); if (s) this.onStep(s); } else this.company.clear();
    // The first frame draws it at no size, so that its shader is ready.
    this.colossus.visible = !this.shown || (this.on.colossus && lit);
    this.shown = true;
  }

  shift(z: number): void { this.company.shift(z); this.wake.value.x += z; this.colossus.position.z += z; }

  dispose(): void { (this.colossus.material as NodeMaterial).dispose(); }
}
